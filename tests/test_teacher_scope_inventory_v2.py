"""Inventory002 extends exact prefix only; never promotes other-scope rows."""
from copy import deepcopy
import json
import os
from pathlib import Path

import pytest
from so101.teacher_scope_inventory import CORRECTED,chunk_allowed,load
from so101.teacher_scope_inventory_v2 import (
    NEW,FAMILY,build_extension,validate_extension,new_role,publish,
)


@pytest.fixture(scope='module')
def actual():
    path=os.environ.get('LEGO_SCOPE_PARENT_INVENTORY')
    if not path:pytest.skip('set LEGO_SCOPE_PARENT_INVENTORY for actual immutable extension audit')
    return load(path),build_extension(Path(path)),Path(path)


def test_exact_old_prefix_and_computed_new_counts(actual):
    old,value,_=actual
    assert validate_extension(value,old)
    assert value['rows'][:len(old['rows'])]==old['rows']
    for group in ('sources','windows','original_grades'):
        assert all(value[group][key]==entry for key,entry in old[group].items())
    assert value['continuous_lineage']==old['continuous_lineage']
    count=value['counts']
    assert count['unique_rows']==576 and count['unique_decisions']==84 and count['families']==4
    assert count['native_ticks']==115200 and count['native_motor_time_s']==57.6
    assert count['roles']==dict(approach=162,closure=168,constant_hold=24,failed_probe=12,lift=56,
        numeric_retention_defective_hold=24,prep=60,recovery=62,transport=8)
    assert count['corrected_constant_hold']==dict(train_candidate_rows=12,train_candidate_windows=1,
        train_candidate_native_ticks=2400,validation_candidate_rows=12,validation_candidate_windows=1,validation_candidate_native_ticks=2400)
    added=value['rows'][len(old['rows']):]
    candidates=[r for r in added if r['scopes'][CORRECTED]['loss_mask']]
    assert len(added)==131 and [r['source_index'] for r in candidates]==list(range(119,131))
    assert all(r['decision_id']==19 and r['split']=='validation' and r['family_id']==FAMILY for r in candidates)
    assert value['windows'][f'{NEW}:19']['corrected_constant_hold']['passed']
    assert not value['consumer_readiness']['ready']
    assert not value['new_wrist_derivative_generated']
    assert not value['grade_semantics']['full_task_success']


def test_boundary_masks_and_byte_identical_rebuild(actual):
    old,value,path=actual
    rebuilt=build_extension(path)
    encode=lambda item:(json.dumps(item,indent=2,allow_nan=False)+'\n').encode()
    assert encode(value)==encode(rebuilt)
    start=next(i for i,r in enumerate(value['rows']) if r['segment']==NEW and r['decision_id']==19)
    assert chunk_allowed(value['rows'],start,1,12)
    assert chunk_allowed(value['rows'],start+3,4,9)
    assert not chunk_allowed(value['rows'],start,4,1)  # No018 history.
    assert not chunk_allowed(value['rows'],start,1,13)  # No outside019 targets.
    assert not chunk_allowed(value['rows'],start+11,1,2)


@pytest.mark.parametrize('bad',['old_mask','old_grade','alias','new_mask','new_numeric_mask',
    'drop','duplicate_alias','family','split','role','clock','evidence','group','boundary',
    'io_ancestry','new_grade','window_history','observer','predicate','numeric_predicate',
    'promote_lift_window','counts','readiness','source_reference','force'])
def test_mutation_guards(actual,bad):
    old,source,_=actual;value=deepcopy(source);added=value['rows'][len(old['rows']):]
    first=added[0];hold=next(r for r in added if r['decision_id']==19)
    window=value['windows'][f'{NEW}:19']
    if bad=='old_mask':value['rows'][0]['scopes'][CORRECTED]['loss_mask']=True
    if bad=='old_grade':next(iter(value['original_grades'].values()))['original_grade_payload']={}
    if bad=='alias':value['continuous_lineage']['combined_is_alias_not_extra_training_rows']=False
    if bad=='new_mask':first['scopes'][CORRECTED].update(candidate=True,loss_mask=True)
    if bad=='new_numeric_mask':first['scopes']['numeric_grip_retention']['loss_mask']=True
    if bad=='drop':value['rows'].pop()
    if bad=='duplicate_alias':value['rows'].append(deepcopy(value['rows'][0]))
    if bad=='family':hold['family_id']='renamed'
    if bad=='split':hold['split']='train'
    if bad=='role':first['role']='constant_hold'
    if bad=='clock':first['start_tick']+=1
    if bad=='evidence':first['source_evidence_sha256']='0'*64
    if bad=='group':hold['temporal_group']=f'{NEW}:18'
    if bad=='boundary':hold['boundary_before']=False
    if bad=='io_ancestry':hold['nonmotor_io_ancestry']=[]
    if bad=='new_grade':value['original_grades'][NEW]['original_grade_payload']['full_task_success']=True
    if bad=='window_history':window['start_index_inclusive']=118
    if bad=='observer':window['actual_native_observer']['settled']=False
    if bad=='predicate':window['corrected_constant_hold']['passed']=False
    if bad=='numeric_predicate':window['numeric_grip_retention']['passed']=False
    if bad=='promote_lift_window':value['windows'][f'{NEW}:18']['corrected_constant_hold']['passed']=True
    if bad=='counts':value['counts']['unique_rows']+=169
    if bad=='readiness':value['consumer_readiness']['ready']=True
    if bad=='source_reference':value['sources'][NEW]['files']['qualification-teacher.json']['sha256']='0'*64
    if bad=='force':value['grade_semantics']['unsupported_lift_force_verified']=True
    with pytest.raises(ValueError):validate_extension(value,old)


def test_immutable_output_and_unreviewed_role(tmp_path):
    with pytest.raises(FileExistsError):publish(tmp_path/'unused',tmp_path)
    with pytest.raises(ValueError):new_role(20)
